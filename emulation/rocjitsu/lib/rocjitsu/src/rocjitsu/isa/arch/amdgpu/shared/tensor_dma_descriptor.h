// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

// Tensor DMA descriptor decoding without wave state, shared with static analysis.

#include "util/bit.h"
#include "util/result.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace rocjitsu {
namespace amdgpu {

namespace tensor_dma_detail {

// The descriptor layout is specified by the AMD CDNA5 ISA, sections 10.11.1
// through 10.11.6, and is also present in the ROCm HIP header
// hip/amd_detail/amd_gfx1250_TDM.h. LLVM's AMDGPUToROCDL lowering at
// a0957bb89e36 emits Group 0 word 0x40000001 for make_gather_dma_base with
// i16 indices. Table 62 selects gather with bit 31, so this word requests a
// dense transfer and the packed row indices are decoded as dense descriptor fields.
//
// acquire_tensor_state treats VADDR3 == VADDR2 as an unused D3 outside gather mode.
// parse_descriptor consumes the resulting arrays literally: null optional
// groups read as zero, zero strides alias coordinates, and gather is rank two.
// For positive tile extents, applying the ISA out-of-bounds rule to an axis with
// zero tensor extent gives zero-filled loads and skipped stores. This is an inference.
// The hardware probes below measured zero tile and tensor extents together.
constexpr uint32_t kGlobalHighBitsMask = (1u << 25) - 1u;

template <size_t WordCount>
[[gnu::always_inline]] inline uint64_t read_bits(const std::array<uint32_t, WordCount> &words,
                                                 uint32_t bit_offset, uint32_t bit_count) {
  if (bit_offset >= WordCount * 32) {
    return 0;
  }
  // Truncate fields at the end of the group before either word extraction.
  const int width = static_cast<int>(
      std::min<size_t>(std::min(bit_count, uint32_t{64}), WordCount * 32 - bit_offset));
  const auto *first = words.data() + bit_offset / 32;
  const int offset = static_cast<int>(bit_offset % 32);
  uint64_t value = util::extract_bits_from_words(first, offset, std::min(width, 32));
  if (width > 32) {
    value |= uint64_t{util::extract_bits_from_words(first + 1, offset, width - 32)} << 32;
  }
  return value;
}

class TensorDmaDescriptor {
public:
  uint32_t count = 0;
  uint64_t global_base = 0;
  uint32_t lds_base = 0;
  uint32_t data_size = 0;
  uint32_t elem_size = 0;
  std::array<uint32_t, 5> tensor_dims{};
  std::array<uint32_t, 5> tile_dims{};
  std::array<uint64_t, 4> global_strides{};
  uint32_t pad_interval = 0;
  uint32_t pad_amount = 0;
  uint32_t lds_increment = 0;
  uint64_t global_increment = 0;
  uint32_t iteration_count = 1;
  uint32_t atomic_barrier_addr = 0;
  uint32_t valid_indices = 0;
  uint32_t tensor_rank = 0;
  std::array<uint32_t, 16> gather_indices{};
  bool gather = false;
  bool gather_indices_32bit = false;
  bool atomic_barrier = false;
  bool iterate = false;
  bool pad = false;

  bool active() const { return count != 0; }

  uint32_t rank() const { return tensor_rank; }

  uint32_t tile_rows() const { return gather ? valid_indices : tile_dims[1]; }
};

/// Populate a default-initialized descriptor with the four sampled register groups.
inline void parse_descriptor(TensorDmaDescriptor &desc, const std::array<uint32_t, 4> &d0,
                             const std::array<uint32_t, 8> &d1, const std::array<uint32_t, 4> &d2,
                             const std::array<uint32_t, 4> &d3) {
  // CDNA5 ISA section 10.11.4, descriptor groups 0 through 3.
  desc.count = d0[0] & 0x3u;
  desc.gather = (d0[0] & (1u << 31)) != 0;
  desc.gather_indices_32bit = desc.gather && (d0[0] & (1u << 30)) != 0;
  desc.lds_base = d0[1];
  desc.global_base =
      static_cast<uint64_t>(d0[2]) | (static_cast<uint64_t>(d0[3] & kGlobalHighBitsMask) << 32);

  desc.data_size = static_cast<uint32_t>(read_bits(d1, 16, 2));
  desc.elem_size = 1u << desc.data_size;
  desc.atomic_barrier = read_bits(d1, 18, 1) != 0;
  desc.iterate = !desc.gather && read_bits(d1, 19, 1) != 0;
  desc.pad = read_bits(d1, 20, 1) != 0;
  if (desc.atomic_barrier) {
    desc.atomic_barrier_addr = static_cast<uint32_t>(read_bits(d1, 32, 16) << 3);
  }
  if (desc.pad) {
    desc.pad_interval = 1u << (static_cast<uint32_t>(read_bits(d1, 22, 3)) + 1);
    desc.pad_amount = static_cast<uint32_t>(read_bits(d1, 25, 7)) + 1;
  }

  desc.tensor_dims[0] = static_cast<uint32_t>(read_bits(d1, 48, 32));
  desc.tensor_dims[1] = static_cast<uint32_t>(read_bits(d1, 80, 32));
  desc.tensor_dims[2] = static_cast<uint32_t>(read_bits(d2, 0, 32));
  if (desc.iterate) {
    desc.lds_increment = static_cast<uint32_t>(read_bits(d2, 32, 32));
  } else {
    desc.tensor_dims[3] = static_cast<uint32_t>(read_bits(d2, 32, 32));
  }
  desc.tensor_dims[4] = static_cast<uint32_t>(read_bits(d3, 48, 32));

  desc.tile_dims[0] = static_cast<uint32_t>(read_bits(d1, 112, 16));
  if (desc.gather) {
    desc.valid_indices = static_cast<uint32_t>(read_bits(d1, 128, 16));
  } else {
    desc.tile_dims[1] = static_cast<uint32_t>(read_bits(d1, 128, 16));
  }
  desc.tile_dims[2] = static_cast<uint32_t>(read_bits(d1, 144, 16));
  if (desc.iterate) {
    desc.iteration_count = static_cast<uint32_t>(read_bits(d2, 112, 16)) + 1;
  } else {
    desc.tile_dims[3] = static_cast<uint32_t>(read_bits(d2, 112, 16));
  }
  desc.tile_dims[4] = static_cast<uint32_t>(read_bits(d3, 80, 16));

  desc.global_strides[0] = read_bits(d1, 160, 48);
  desc.global_strides[1] = read_bits(d1, 208, 48);
  if (desc.iterate) {
    desc.global_increment = read_bits(d2, 64, 48);
  } else {
    desc.global_strides[2] = read_bits(d2, 64, 48);
  }
  desc.global_strides[3] = read_bits(d3, 0, 48);

  if (desc.gather) {
    // CDNA5 gather mode is always a 2D row gather/scatter. tensor_dim1 is the
    // row bound even when its value is zero.
    desc.tensor_rank = 2;
  } else {
    for (uint32_t dim = static_cast<uint32_t>(desc.tile_dims.size()); dim > 0; --dim) {
      if (desc.tile_dims[dim - 1] != 0) {
        desc.tensor_rank = dim;
        break;
      }
    }
  }

  if (desc.gather) {
    if (desc.gather_indices_32bit) {
      for (uint32_t index = 0; index < 4; ++index) {
        desc.gather_indices[index] = d2[index];
      }
      for (uint32_t index = 0; index < 4; ++index) {
        desc.gather_indices[index + 4] = d3[index];
      }
    } else {
      for (uint32_t index = 0; index < 4; ++index) {
        desc.gather_indices[index * 2] = d2[index] & 0xffffu;
        desc.gather_indices[index * 2 + 1] = (d2[index] >> 16) & 0xffffu;
        desc.gather_indices[index * 2 + 8] = d3[index] & 0xffffu;
        desc.gather_indices[index * 2 + 9] = (d3[index] >> 16) & 0xffffu;
      }
    }
  }
}

// Keep original dimension numbers because strides and bounds refer to descriptor axes.
class TensorDmaLayout {
public:
  explicit TensorDmaLayout(const TensorDmaDescriptor &desc) {
    for (uint32_t dim = 0; dim < desc.rank(); ++dim) {
      // gfx1250 descriptor_fields.hip used dense i32 transfers with matching tile and
      // tensor extents. Load/store cases 2/6 used {4,0,2}, strides {99,8} in elements.
      // Cases 3/7 used {4,2,0,2}, strides {8,99,24}. With no padding or iteration,
      // both kept LDS[i] = 0x80000000 + i and global[i] = 1000 + i at the destination.
      // A positive tensor extent keeps a zero higher tile dimension unused.
      if (dim != 0 && !desc.gather && desc.tile_dims[dim] == 0 && desc.tensor_dims[dim] != 0) {
        continue;
      }
      dimensions_[dimension_count_++] = dim;
      empty_ |= desc.tensor_dims[dim] == 0;
    }
  }

  std::span<const uint32_t> dimensions() const { return {dimensions_.data(), dimension_count_}; }
  bool empty() const { return empty_; }

private:
  std::array<uint32_t, 5> dimensions_{};
  uint32_t dimension_count_ = 0;
  bool empty_ = false;
};

/// @brief Count the elements materialized by a tensor DMA instruction.
/// @details Gather mode uses valid_indices * tile_dims[0]. Dense mode includes
/// every iteration. A zero tile_dims[0] makes the instruction a NOP whatever the
/// higher tile dimensions (CDNA5 ISA 10.11.4, D# field tile_dim0). The model
/// also counts zero elements when a dense interior axis has both zero tile and
/// zero tensor extents. Both cases produce no LDS access ranges. Arithmetic
/// overflow returns std::nullopt.
///
/// A NOP tile and a gather with no valid indices are still active descriptors:
/// with atomic_barrier set, they validate the barrier address and send exactly
/// one barrier arrival. Only a NULL tensor skips both, as the ISA specifies
/// (CDNA5 ISA 10.11.4, D# field count). The published ISA does not state the
/// barrier behavior of a NOP tile; this is the emulator's chosen semantics, not
/// established hardware behavior.
inline std::optional<uint64_t> tensor_element_count(const TensorDmaDescriptor &desc,
                                                    const TensorDmaLayout &layout) {
  if (desc.rank() == 0 || desc.tile_dims[0] == 0) {
    return uint64_t{0};
  }
  if (desc.gather) {
    return util::checked_mul(uint64_t{desc.valid_indices}, uint64_t{desc.tile_dims[0]});
  }

  uint64_t elements_per_iteration = 1;
  for (uint32_t dim : layout.dimensions()) {
    const auto product = util::checked_mul(elements_per_iteration, uint64_t{desc.tile_dims[dim]});
    if (!product) [[unlikely]] {
      return std::nullopt;
    }
    elements_per_iteration = *product;
  }
  const uint64_t iterations = desc.iterate ? desc.iteration_count : 1;
  return util::checked_mul(elements_per_iteration, iterations);
}

inline util::Result validate_supported_descriptor(const TensorDmaDescriptor &desc,
                                                  const TensorDmaLayout &layout) {
  // The in-tree HIP descriptor API and LLVM lowering only produce the boolean
  // count encodings 0 (disabled) and 1 (active).
  if (desc.count > 1) [[unlikely]] {
    return util::Result::failure();
  }
  if (desc.elem_size != 1 && desc.elem_size != 2 && desc.elem_size != 4 && desc.elem_size != 8)
      [[unlikely]] {
    return util::Result::failure();
  }
  const uint32_t rank = desc.rank();
  if (desc.gather) {
    if (rank != 2) [[unlikely]] {
      return util::Result::failure();
    }
    // Zero valid indices or a zero tile_dims[0] is a NOP; see tensor_element_count.
    const uint32_t max_indices = desc.gather_indices_32bit ? 8 : 16;
    if (desc.valid_indices > max_indices) [[unlikely]] {
      return util::Result::failure();
    }
    return tensor_element_count(desc, layout) ? util::Result::success() : util::Result::failure();
  }
  // A zero-width tile can drain an iterating prefetch with the other dimensions unset.
  if (rank == 0 || desc.tile_dims[0] == 0) {
    return util::Result::success();
  }
  if (desc.iterate && (rank < 2 || rank > 3)) [[unlikely]] {
    return util::Result::failure();
  }
  if (!tensor_element_count(desc, layout)) [[unlikely]] {
    return util::Result::failure();
  }
  return util::Result::success();
}

/// @brief Tensor DMA LDS padding fields converted from descriptor dwords to bytes.
struct TensorDmaLdsPadding {
  uint64_t interval_bytes = 0;
  uint64_t amount_bytes = 0;
};

/// @brief Convert the descriptor's dword padding units to bytes.
/// @details The ISA applies padding only to memory-to-LDS transfers. Stores read the ordinary
/// dense LDS stream and ignore these fields.
inline TensorDmaLdsPadding tensor_dma_lds_padding(const TensorDmaDescriptor &desc) {
  return {.interval_bytes = uint64_t{desc.pad_interval} * sizeof(uint32_t),
          .amount_bytes = uint64_t{desc.pad_amount} * sizeof(uint32_t)};
}

/// @brief Offset of the last element's first LDS byte from the descriptor's LDS base.
/// @details Padding restarts with each iterated tile, so pad the last element's offset
/// within a tile, then add the final iteration's start (see tensor_dma_lds_byte).
/// Arithmetic overflow and a zero padding interval return std::nullopt.
/// @pre total_elements is the nonzero tensor_element_count of the descriptor.
inline std::optional<uint64_t> tensor_dma_last_lds_byte(const TensorDmaDescriptor &desc,
                                                        uint64_t total_elements,
                                                        bool store_from_lds) {
  const uint64_t iterations = desc.gather ? 1 : (desc.iterate ? desc.iteration_count : 1);
  const uint64_t elements_per_iteration = total_elements / iterations;
  auto max_tile_byte = util::checked_mul(elements_per_iteration - 1, uint64_t{desc.elem_size});
  if (!max_tile_byte) {
    return std::nullopt;
  }
  if (desc.pad && !store_from_lds) {
    const TensorDmaLdsPadding padding = tensor_dma_lds_padding(desc);
    if (padding.interval_bytes == 0) {
      return std::nullopt;
    }
    const auto extra =
        util::checked_mul(*max_tile_byte / padding.interval_bytes, padding.amount_bytes);
    max_tile_byte = extra ? util::checked_add(*max_tile_byte, *extra) : std::nullopt;
    if (!max_tile_byte) {
      return std::nullopt;
    }
  }
  const auto final_iteration_lds = util::checked_mul(iterations - 1, uint64_t{desc.lds_increment});
  const auto final_iteration_byte =
      final_iteration_lds ? util::checked_mul(*final_iteration_lds, uint64_t{desc.elem_size})
                          : std::nullopt;
  return final_iteration_byte ? util::checked_add(*final_iteration_byte, *max_tile_byte)
                              : std::nullopt;
}

} // namespace tensor_dma_detail

} // namespace amdgpu
} // namespace rocjitsu
