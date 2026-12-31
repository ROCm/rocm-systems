// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/lds.h"
#include "rocjitsu/vm/amdgpu/cu/lds_barrier_cell.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/plugins/lds_barrier_arrival_observation.h"
#include "rocjitsu/vm/plugins/tensor_dma_issue_observation.h"
#include "rocjitsu/vm/plugins/tensor_dma_memory_access_observation.h"
#include "util/bit.h"
#include "util/log.h"
#include "util/result.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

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
constexpr int kSgprNull = 124;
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

template <size_t N>
util::FailureOr<std::array<uint32_t, N>> read_sgpr_group(const Wavefront &wf, int reg,
                                                         bool allow_null) {
  std::array<uint32_t, N> words{};
  if (reg == kSgprNull) {
    if (allow_null) {
      return words;
    }
    return util::Result::failure();
  }
  if (reg < 0 || reg > 105 || static_cast<size_t>(reg) + N > 106) [[unlikely]] {
    return util::Result::failure();
  }
  const uint32_t base = wf.sgpr_alloc().base + static_cast<uint32_t>(reg);
  auto group = amdgpu::RegisterAccess(wf).read_sgpr_region(base, static_cast<uint32_t>(N));
  if (!group.valid()) [[unlikely]] {
    return util::Result::failure();
  }
  for (size_t i = 0; i < N; ++i) {
    words[i] = group.dword(static_cast<uint32_t>(i));
  }
  return words;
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

class TensorDmaTransferElement {
public:
  uint64_t global_address = 0;
  uint32_t lds_address = 0;
  /// Trailing bytes outside the wave's LDS allocation. Loads drop them; stores
  /// read zero. Both are simulator modeling choices; see append_copy.
  uint8_t lds_dropped_bytes = 0;
  bool in_bounds = false;
};

class TensorDmaState final : public DynamicInstState {
public:
  TensorDmaState(const TensorDmaDescriptor &descriptor, bool store)
      : desc(descriptor), store_from_lds(store) {
    tag_ = TENSOR_DMA;
  }

  static constexpr size_t kMaxRetainedTileBytes = 64 * 1024;

  bool retire_for_reuse() noexcept override {
    if (transfer_token.pending() || outcome != VmAccessOutcome::Complete) {
      return false;
    }
    access.reset();
    clear_reusable_memory_buffer(elements);
    // One scratch slot per CU. Bound retained tile storage and clear it so
    // resizing the payload zero-fills all masked and out-of-range bytes.
    if (payload.capacity() > kMaxRetainedTileBytes) {
      std::vector<uint8_t>().swap(payload);
    } else {
      payload.clear();
    }
    return true;
  }

  void reset_for_reuse(const TensorDmaDescriptor &descriptor, bool store) noexcept {
    tag_ = TENSOR_DMA;
    desc = descriptor;
    dense_lds_base.reset();
    completed_bytes = 0;
    next_element = 0;
    pc = 0;
    store_from_lds = store;
    completion_committed = false;
    observation_reported = false;
  }

  TensorDmaDescriptor desc;
  std::optional<GpuVmAccess> access;
  VmTransferToken transfer_token;
  std::vector<TensorDmaTransferElement> elements;
  // LDS-resident 2D loads recover addresses from the descriptor. The payload
  // and retry cursor retain tile order. Dense loads stage no trailing masked rows.
  std::optional<uint32_t> dense_lds_base;
  size_t dense_element_count() const { return size_t{desc.tile_dims[0]} * desc.tile_rows(); }
  size_t dense_row_end() const {
    // Gather rows can be masked anywhere in tile order.
    const uint32_t rows =
        desc.gather ? desc.valid_indices : std::min(desc.tile_dims[1], desc.tensor_dims[1]);
    return desc.tensor_dims[0] ? size_t{desc.tile_dims[0]} * rows : 0;
  }
  size_t dense_in_bounds_count() const {
    size_t rows = std::min(desc.tile_dims[1], desc.tensor_dims[1]);
    if (desc.gather) {
      rows = static_cast<size_t>(
          std::ranges::count_if(std::span(desc.gather_indices).first(desc.valid_indices),
                                [&](uint32_t index) { return index < desc.tensor_dims[1]; }));
    }
    return std::min(desc.tile_dims[0], desc.tensor_dims[0]) * rows;
  }
  // Preserve the element walker's contiguous reads across adjacent source
  // rows. The stride can be smaller than the width, so indices need not be
  // consecutive. Validated rows make the offset differences representable.
  size_t gather_valid_run(size_t element) const {
    const size_t width = desc.tile_dims[0];
    const size_t row = element / width;
    const auto &indices = desc.gather_indices;
    if (row >= desc.valid_indices || indices[row] >= desc.tensor_dims[1]) {
      return 0;
    }
    if (desc.tensor_dims[0] < width) {
      const size_t column = element % width;
      return column < desc.tensor_dims[0] ? desc.tensor_dims[0] - column : 0;
    }
    size_t end = row + 1;
    while (end < desc.valid_indices && indices[end] < desc.tensor_dims[1] &&
           indices[end] > indices[end - 1] &&
           uint64_t{indices[end] - indices[end - 1]} * desc.global_strides[0] == width) {
      ++end;
    }
    return end * width - element;
  }
  // Length of the in-bounds run starting at this tile element.
  size_t dense_valid_run(size_t element) const {
    if (desc.gather) {
      return gather_valid_run(element);
    }
    const size_t end = dense_row_end();
    if (element >= end) {
      return 0;
    }
    if (desc.tile_dims[0] <= desc.tensor_dims[0]) {
      return end - element;
    }
    const size_t col = element % desc.tile_dims[0];
    return col < desc.tensor_dims[0] ? desc.tensor_dims[0] - col : 0;
  }
  // Merge the final masked columns with any trailing masked rows.
  size_t dense_masked_run(size_t element) const {
    const size_t width = desc.tile_dims[0];
    const size_t to_next_row = width - element % width;
    return element + to_next_row < dense_row_end() ? to_next_row : dense_element_count() - element;
  }
  uint64_t dense_global_address(size_t element) const {
    const uint32_t width = desc.tile_dims[0];
    const size_t row = element / width;
    const uint64_t index = desc.gather ? desc.gather_indices[row] : row;
    const uint64_t offset = index * desc.global_strides[0] + element % width;
    return desc.global_base + offset * desc.elem_size;
  }
  // Payload is in tile order. Stores snapshot LDS at issue, and loads publish to
  // LDS only after the last global access completes.
  std::vector<uint8_t> payload;
  std::size_t completed_bytes = 0; // Within next_element when a transfer suspends.
  std::size_t next_element = 0;
  /// PC of the tensor DMA instruction. A deferred transfer completes after the
  /// wave's PC has advanced past it.
  uint64_t pc = 0;
  VmAccessOutcome outcome = VmAccessOutcome::Complete;
  bool store_from_lds = false;
  bool completion_committed = false;
  bool observation_reported = false;
};

// Bound the per-instruction transfer metadata and payload allocations.
inline constexpr uint64_t kMaxMaterializedElements = 1u << 20;

/// @brief Prove that every reachable in-bounds global byte address is representable.
/// @details A fully masked transfer is valid because it forms no global address.
inline bool validate_global_address_range(const TensorDmaDescriptor &desc,
                                          const TensorDmaLayout &layout) {
  std::optional<uint64_t> max_global_element;
  auto include_element = [&](uint64_t element) {
    max_global_element = std::max(max_global_element.value_or(0), element);
  };

  if (desc.gather) {
    if (!layout.empty()) {
      const uint64_t extent0 = std::min<uint64_t>(desc.tile_dims[0], desc.tensor_dims[0]);
      for (uint32_t idx = 0; idx < desc.valid_indices; ++idx) {
        const uint32_t gather_index = desc.gather_indices[idx];
        if (extent0 == 0 || gather_index >= desc.tensor_dims[1]) {
          continue;
        }
        const auto row = util::checked_mul(uint64_t{gather_index}, desc.global_strides[0]);
        const auto last = row ? util::checked_add(*row, extent0 - 1) : std::nullopt;
        if (!last) [[unlikely]] {
          return false;
        }
        include_element(*last);
      }
    }
  } else if (!layout.empty()) {
    // Each iteration uses the same tensor bounds at its own base. The highest
    // reachable address is the last in-bounds tile element at the last base.
    const uint32_t last_iteration = desc.iterate ? desc.iteration_count - 1 : 0;
    std::optional<uint64_t> last =
        util::checked_mul(uint64_t{last_iteration}, desc.global_increment);
    for (uint32_t dim : layout.dimensions()) {
      const uint32_t extent = std::min(desc.tile_dims[dim], desc.tensor_dims[dim]);
      if (extent == 0) {
        return true;
      }
      const uint64_t stride = dim == 0 ? 1 : desc.global_strides[dim - 1];
      const auto delta = util::checked_mul(uint64_t{extent - 1}, stride);
      last = last && delta ? util::checked_add(*last, *delta) : std::nullopt;
    }
    if (!last) [[unlikely]] {
      return false;
    }
    include_element(*last);
  }

  if (!max_global_element) {
    return true;
  }
  const auto max_global_byte = util::checked_mul(*max_global_element, uint64_t{desc.elem_size});
  const auto max_global_address =
      max_global_byte ? util::checked_add(desc.global_base, *max_global_byte) : std::nullopt;
  return max_global_address &&
         util::checked_add(*max_global_address, uint64_t{desc.elem_size - 1}).has_value();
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

/// @brief Byte offset, from the descriptor's LDS base, of one tile element.
/// @details Each iterated tile starts lds_increment elements after the previous
/// one (CDNA5 ISA 10.11.3.1), and padding applies within a tile (10.11.2). The
/// ISA leaves the padding counter's state between tiles unspecified; rocjitsu
/// restarts it with each tile (issue #14661), so padding applies to the
/// element's offset within its tile only. Stores ignore padding. Address
/// formation is proven safe by
/// validate_materialization_address_ranges, so the arithmetic is unchecked.
inline uint64_t tensor_dma_lds_byte(const TensorDmaDescriptor &desc, bool store_from_lds,
                                    uint64_t iteration_lds_element, uint64_t tile_element) {
  uint64_t tile_byte = tile_element * desc.elem_size;
  if (desc.pad && !store_from_lds) {
    const TensorDmaLdsPadding padding = tensor_dma_lds_padding(desc);
    tile_byte += (tile_byte / padding.interval_bytes) * padding.amount_bytes;
  }
  return iteration_lds_element * desc.elem_size + tile_byte;
}

/// @brief Exclusive absolute CU byte address at which the wave's LDS
/// allocation ends, clamped to the CU's LDS backing size. The allocation can
/// end before the CU's LDS does; transfer bytes at or past it are dropped.
inline uint64_t tensor_dma_lds_allocation_end(const Wavefront &wf) {
  return std::min<uint64_t>(wf.lds().size_bytes(),
                            uint64_t{wf.lds_base()} + uint64_t{wf.lds_size()});
}

/// @brief Prove that global and LDS address formation is safe before materialization.
/// @details The proof includes load padding, allowing the element walker and append_copy to use
/// unchecked 64-bit arithmetic. An out-of-range LDS address does not abort the transfer (CDNA5 ISA
/// 10.11.6, "Xnack, Memviol and Out-of-Bounds Behavior"); append_copy drops the out-of-range
/// bytes silently. That section also reports the LDS violation as a MEMVIOL after the descriptor
/// is processed when LDS_CONFIG.ADDR_OUT_OF_RANGE_REPORTING == 1; that reporting is not modeled.
/// Use the same wave LDS window as DS and FLAT-LDS. For CDNA5, the dispatcher
/// rounds wf.lds_size() to the 2048-byte allocation granule (CDNA5 ISA 3.3.4).
/// Requiring the atomic-barrier cell to lie within the allocation is simulator validation, not a
/// rule of that section. allocation_end is tensor_dma_lds_allocation_end(wf).
inline bool validate_materialization_address_ranges(const TensorDmaDescriptor &desc,
                                                    const TensorDmaLayout &layout,
                                                    const Wavefront &wf, bool store_from_lds,
                                                    uint64_t allocation_end) {
  // Barrier completion writes eight bytes even when the transfer has no elements.
  if (desc.atomic_barrier) {
    const auto barrier_address =
        util::checked_add(uint64_t{wf.lds_base()}, uint64_t{desc.atomic_barrier_addr});
    const auto barrier_end =
        barrier_address ? util::checked_add(*barrier_address, uint64_t{8}) : std::nullopt;
    if (!barrier_end || *barrier_end > allocation_end) [[unlikely]] {
      return false;
    }
  }
  const auto total_elements = tensor_element_count(desc, layout);
  if (!total_elements) {
    return false;
  }
  if (*total_elements == 0) {
    return true;
  }

  const uint64_t iterations = desc.gather ? 1 : (desc.iterate ? desc.iteration_count : 1);
  if (!validate_global_address_range(desc, layout)) [[unlikely]] {
    return false;
  }

  // Padding restarts with each iterated tile, so pad the last element's offset
  // within a tile, then add the final iteration's start (see tensor_dma_lds_byte).
  const uint64_t elements_per_iteration = *total_elements / iterations;
  auto max_tile_byte = util::checked_mul(elements_per_iteration - 1, uint64_t{desc.elem_size});
  if (!max_tile_byte) [[unlikely]] {
    return false;
  }
  if (desc.pad && !store_from_lds) {
    const TensorDmaLdsPadding padding = tensor_dma_lds_padding(desc);
    if (padding.interval_bytes == 0) [[unlikely]] {
      return false;
    }
    const auto extra =
        util::checked_mul(*max_tile_byte / padding.interval_bytes, padding.amount_bytes);
    max_tile_byte = extra ? util::checked_add(*max_tile_byte, *extra) : std::nullopt;
    if (!max_tile_byte) [[unlikely]] {
      return false;
    }
  }
  const auto final_iteration_lds = util::checked_mul(iterations - 1, uint64_t{desc.lds_increment});
  const auto final_iteration_byte =
      final_iteration_lds ? util::checked_mul(*final_iteration_lds, uint64_t{desc.elem_size})
                          : std::nullopt;
  const auto max_lds_byte = final_iteration_byte
                                ? util::checked_add(*final_iteration_byte, *max_tile_byte)
                                : std::nullopt;
  if (!max_lds_byte) [[unlikely]] {
    return false;
  }

  const auto descriptor_base = util::checked_add(uint64_t{wf.lds_base()}, uint64_t{desc.lds_base});
  const auto last_address =
      descriptor_base ? util::checked_add(*descriptor_base, *max_lds_byte) : std::nullopt;
  const auto transfer_end =
      last_address ? util::checked_add(*last_address, uint64_t{desc.elem_size}) : std::nullopt;
  return descriptor_base && transfer_end;
}

/// @brief Append one transfer element after the descriptor-wide address proof.
/// @details LDS bytes at or past lds_allocation_end, tensor_dma_lds_allocation_end(wf), are
/// dropped.
/// @pre The descriptor and wave passed validate_supported_descriptor and
/// validate_materialization_address_ranges.
inline void append_copy(TensorDmaState &state, Wavefront &wf, uint64_t lds_allocation_end,
                        uint64_t global_element, uint64_t iteration_lds_element,
                        uint64_t tile_element, bool in_bounds) {
  const TensorDmaDescriptor &desc = state.desc;
  const uint64_t global_address =
      in_bounds ? desc.global_base + global_element * desc.elem_size : 0;
  const uint64_t lds_byte =
      tensor_dma_lds_byte(desc, state.store_from_lds, iteration_lds_element, tile_element);

  // The tensor DMA section (CDNA5 ISA 10.11.6) specifies that processing of the descriptor
  // continues past an out-of-range LDS address. It does not establish the width of the LDS
  // address calculation, how an element that straddles the end of the allocation is handled, or
  // what a store reads from out-of-range LDS. rocjitsu uses a byte-prefix model: it forms the
  // address in 64 bits, so it never wraps back into LDS; keeps a straddling element's in-range
  // leading bytes and drops the rest; and has a store read the dropped bytes as zero. An i32
  // store at offset 254 of a 256-byte allocation therefore stores two bytes from LDS and two zero
  // bytes.
  //
  // Ordinary LDS instructions follow a different rule (CDNA5 ISA 3.3.4.1): the range check is per
  // byte in UNALIGNED mode and per DWORD in DWORD mode, and a multi-DWORD load returns zero for
  // any DWORD that is partly out of range. The byte-prefix model is not derived from that rule.
  const uint64_t lds_address = uint64_t{wf.lds_base()} + uint64_t{desc.lds_base} + lds_byte;
  const uint64_t lds_bytes =
      lds_address < lds_allocation_end
          ? std::min<uint64_t>(desc.elem_size, lds_allocation_end - lds_address)
          : 0;
  TensorDmaTransferElement element{
      .global_address = global_address,
      .lds_address = lds_bytes ? static_cast<uint32_t>(lds_address) : kInvalidLdsAddress,
      .lds_dropped_bytes = static_cast<uint8_t>(desc.elem_size - lds_bytes),
      .in_bounds = in_bounds};
  state.elements.push_back(element);
}

// Padding follows the tile's byte stream, independently of row boundaries.
// The compact representation requires every interval to contain whole elements.
template <typename Visitor>
inline void for_each_dense_lds_range(const TensorDmaState &state, Visitor visit) {
  // Descriptor validation bounds this product even for a fully masked tile.
  const auto bytes = static_cast<uint32_t>(state.dense_element_count() * state.desc.elem_size);
  const auto padding = tensor_dma_lds_padding(state.desc);
  if (!state.desc.pad || padding.amount_bytes == 0) {
    visit(*state.dense_lds_base, 0u, bytes);
    return;
  }
  uint64_t address = *state.dense_lds_base;
  for (uint32_t offset = 0; offset < bytes;) {
    const auto count =
        static_cast<uint32_t>(std::min<uint64_t>(bytes - offset, padding.interval_bytes));
    visit(static_cast<uint32_t>(address), offset, count);
    offset += count;
    address += count + padding.amount_bytes;
  }
}

// Publish whole padded intervals under one residency check. The dense descriptor
// already proves the padded end is in the workgroup's allocation.
inline bool try_copy_padded_lds(const TensorDmaState &state, Lds &lds) {
  const auto [interval, gap] = tensor_dma_lds_padding(state.desc);
  const size_t bytes = state.dense_element_count() * state.desc.elem_size;
  const size_t staged = state.payload.size();
  if (!interval || bytes < interval || staged > bytes || bytes % interval || staged % interval) {
    return false;
  }
  const uint64_t span = bytes + (bytes / interval - 1) * gap;
  auto dst = lds.materialized_write_range(*state.dense_lds_base, span);
  if (dst.empty()) {
    return false;
  }
  size_t offset = 0;
  for (size_t i = 0; i < staged; i += interval) {
    std::memcpy(dst.data() + offset, state.payload.data() + i, interval);
    offset += interval + gap;
  }
  for (size_t i = staged; i < bytes; i += interval) {
    // A wide masked suffix can already contain zeros. For the largest
    // encoded interval, compare the resident bytes before dirtying the
    // cache lines. Smaller intervals favor an unconditional fill.
    static constexpr std::array<uint8_t, 256 * sizeof(uint32_t)> zeros{};
    if (interval != zeros.size() || std::memcmp(dst.data() + offset, zeros.data(), interval)) {
      std::memset(dst.data() + offset, 0, interval);
    }
    offset += interval + gap;
  }
  return true;
}

// Copy contiguous LDS runs together, preserving tile order for overlapping
// iterations. A clipped element copies only its in-range prefix.
inline void copy_tensor_lds(TensorDmaState &state, Wavefront &wf) {
  if (state.dense_lds_base) {
    const auto staged = static_cast<uint32_t>(state.payload.size());
    auto &lds = wf.lds();
    if (state.desc.pad && try_copy_padded_lds(state, lds)) {
      return;
    }
    for_each_dense_lds_range(state, [&](uint32_t address, uint32_t offset, uint32_t bytes) {
      const uint32_t copied = offset < staged ? std::min(bytes, staged - offset) : 0;
      if (copied) {
        lds.write(address, state.payload.data() + offset, copied);
      }
      if (copied < bytes) {
        lds.zero_range(address + copied, bytes - copied);
      }
    });
    return;
  }
  const uint32_t size = state.desc.elem_size;
  for (size_t i = 0; i < state.elements.size();) {
    const auto &first = state.elements[i];
    uint32_t bytes = size - first.lds_dropped_bytes;
    if (!bytes || (state.store_from_lds && !first.in_bounds)) {
      ++i;
      continue;
    }
    const size_t start = i++;
    while (!state.elements[i - 1].lds_dropped_bytes && i < state.elements.size()) {
      const auto &next = state.elements[i];
      if (next.lds_dropped_bytes == size || (state.store_from_lds && !next.in_bounds) ||
          next.lds_address != uint64_t{first.lds_address} + bytes) {
        break;
      }
      bytes += size - next.lds_dropped_bytes;
      ++i;
    }
    auto *payload = state.payload.data() + start * size;
    if (state.store_from_lds) {
      std::as_const(wf.lds()).read(first.lds_address, payload, bytes);
    } else {
      wf.lds().write(first.lds_address, payload, bytes);
    }
  }
}

template <typename Visitor>
inline void for_each_gather_tensor_element(const TensorDmaDescriptor &desc,
                                           const TensorDmaLayout &layout, Visitor &visit) {
  for (uint32_t idx = 0; idx < desc.valid_indices; ++idx) {
    const uint32_t gather_index = desc.gather_indices[idx];
    for (uint32_t coord0 = 0; coord0 < desc.tile_dims[0]; ++coord0) {
      const bool in_bounds =
          !layout.empty() && coord0 < desc.tensor_dims[0] && gather_index < desc.tensor_dims[1];
      uint64_t global_element = 0;
      if (in_bounds) {
        global_element = coord0 + uint64_t{gather_index} * desc.global_strides[0];
      }

      const uint64_t tile_element = uint64_t{idx} * desc.tile_dims[0] + coord0;
      visit(global_element, /*iteration_lds_element=*/0, tile_element, in_bounds);
    }
  }
}

template <typename Visitor>
inline void for_each_dense_tensor_element(const TensorDmaDescriptor &desc,
                                          const TensorDmaLayout &layout, Visitor &visit) {
  const std::span<const uint32_t> dimensions = layout.dimensions();
  if (dimensions.empty()) {
    return;
  }

  uint64_t element_count = 1;
  for (uint32_t dim : dimensions) {
    element_count *= desc.tile_dims[dim];
  }
  if (element_count == 0) {
    return;
  }

  const uint32_t iteration_count = desc.iterate ? desc.iteration_count : 1;
  for (uint32_t iter = 0; iter < iteration_count; ++iter) {
    const uint64_t iteration_offset = uint64_t{iter} * desc.global_increment;
    const uint64_t iteration_lds = uint64_t{iter} * desc.lds_increment;
    // gfx1250 iteration_bounds.hip cases 1/5 used a dense i32 2x3 tensor, 2x2 tile,
    // row stride 4, two iterations, increments of 8 global and 4 LDS elements, no padding.
    // The second load/store transferred global words 12/13 to/from LDS words 6/7.
    // For tiles with a locally out-of-bounds row, the model repeats the coordinate checks.
    // Adjacent elements advance along dimension zero. Decode the slower-varying
    // coordinates once per row, including when the tile extends beyond the tensor.
    const uint32_t width = desc.tile_dims[0];
    for (uint64_t row = 0; row < element_count / width; ++row) {
      uint64_t remaining = row;
      uint64_t row_base = iteration_offset;
      bool row_in_bounds = !layout.empty();
      for (uint32_t dim : dimensions.subspan(1)) {
        const uint32_t coord = static_cast<uint32_t>(remaining % desc.tile_dims[dim]);
        remaining /= desc.tile_dims[dim];
        if (coord >= desc.tensor_dims[dim]) {
          row_in_bounds = false;
          break;
        }
        row_base += uint64_t{coord} * desc.global_strides[dim - 1];
      }
      const uint64_t tile_base = row * width;
      const uint32_t valid_width = row_in_bounds ? std::min(width, desc.tensor_dims[0]) : 0;
      for (uint32_t x = 0; x < valid_width; ++x) {
        visit(row_base + x, iteration_lds, tile_base + x, true);
      }
      for (uint32_t x = valid_width; x < width; ++x) {
        visit(0, iteration_lds, tile_base + x, false);
      }
    }
  }
}

/// @brief Visit every transfer element using the descriptor-wide address proof.
/// @pre The descriptor passed validate_supported_descriptor and
/// validate_materialization_address_ranges for the wave that will consume the addresses.
template <typename Visitor>
inline void for_each_tensor_element(const TensorDmaDescriptor &desc, const TensorDmaLayout &layout,
                                    Visitor &&visit) {
  if (desc.gather) {
    for_each_gather_tensor_element(desc, layout, visit);
  } else {
    for_each_dense_tensor_element(desc, layout, visit);
  }
}

inline util::Result prepare_tensor(TensorDmaState &state, Wavefront &wf) {
  const TensorDmaDescriptor &desc = state.desc;
  const TensorDmaLayout layout(desc);
  if (validate_supported_descriptor(desc, layout).failed()) [[unlikely]] {
    return util::Result::failure();
  }
  const auto element_count = tensor_element_count(desc, layout);
  if (!element_count) [[unlikely]] {
    return util::Result::failure();
  }
  // A transfer with zero elements needs no GPU memory.
  if (*element_count != 0 && !wf.has_gpu_memory()) [[unlikely]] {
    return util::Result::failure();
  }
  // Iterations may legally reuse LDS through a zero or overlapping increment.
  // This separate simulator limit bounds the eager host representation.
  if (*element_count > kMaxMaterializedElements) [[unlikely]] {
    util::Logger::warn(
        std::format("tensor DMA materialization limit exceeded: {} elements requested, limit is {}",
                    *element_count, kMaxMaterializedElements));
    return util::Result::failure();
  }
  const uint64_t lds_allocation_end = tensor_dma_lds_allocation_end(wf);
  if (!validate_materialization_address_ranges(desc, layout, wf, state.store_from_lds,
                                               lds_allocation_end)) [[unlikely]] {
    return util::Result::failure();
  }
  const uint64_t lds_base = uint64_t{wf.lds_base()} + desc.lds_base;
  // Higher axes of a single-plane tile contribute only coordinate zero.
  // That coordinate is still masked if a higher tensor extent is zero.
  const bool single_plane = desc.rank() == 2 || (desc.rank() > 2 && !layout.empty() &&
                                                 *element_count == state.dense_element_count());
  if (!state.store_from_lds && !desc.iterate && single_plane && desc.tile_dims[0] &&
      desc.tile_rows() &&
      (!desc.pad || tensor_dma_lds_padding(desc).interval_bytes % desc.elem_size == 0) &&
      lds_base + tensor_dma_lds_byte(desc, false, 0, *element_count - 1) + desc.elem_size <=
          lds_allocation_end) {
    state.dense_lds_base = static_cast<uint32_t>(lds_base);
  } else {
    state.elements.reserve(static_cast<size_t>(*element_count));
    auto append_element = [&](uint64_t global_element, uint64_t iteration_lds_element,
                              uint64_t tile_element, bool in_bounds) {
      append_copy(state, wf, lds_allocation_end, global_element, iteration_lds_element,
                  tile_element, in_bounds);
    };
    for_each_tensor_element(desc, layout, append_element);
  }
  const auto staged_elements =
      state.dense_lds_base ? state.dense_row_end() : static_cast<size_t>(*element_count);
  state.payload.resize(staged_elements * desc.elem_size);
  if (state.store_from_lds) {
    copy_tensor_lds(state, wf);
  }

  // A transfer with zero elements makes no global request, so it needs no VM
  // binding either.
  if (*element_count != 0 && wf.address_space()) {
    state.access = wf.snapshot_vm_access();
    if (!state.access) {
      state.outcome = VmAccessOutcome::Faulted;
    }
  }
  return util::Result::success();
}

/// @brief Fill deferred observed addresses using the descriptor-wide address proof.
/// @details Address formation matches append_copy and therefore avoids per-element overflow checks.
/// @pre context points to a descriptor that passed validate_supported_descriptor and
/// validate_materialization_address_ranges during prepare_tensor.
inline bool materialize_observed_addresses(const void *context, std::span<uint64_t> addresses) {
  if (!context) {
    return false;
  }
  const auto &desc = *static_cast<const TensorDmaDescriptor *>(context);
  const TensorDmaLayout layout(desc);
  size_t next_address = 0;
  bool fits = true;
  auto collect_address = [&](uint64_t global_element, uint64_t, uint64_t, bool in_bounds) {
    if (!in_bounds) {
      return;
    }
    if (next_address == addresses.size()) {
      fits = false;
      return;
    }
    addresses[next_address++] = desc.global_base + global_element * desc.elem_size;
  };
  for_each_tensor_element(desc, layout, collect_address);
  return fits && next_address == addresses.size();
}

/// @brief Merge the LDS bytes a transfer touches into runs, in element order.
/// @details Loads write every element; out-of-tensor elements are zero-filled,
/// in runs marked zero_fill that do not merge with copied elements. Stores read
/// only in-bounds elements. Bytes outside the wave's LDS allocation are omitted.
inline std::vector<TensorDmaLdsRange> tensor_dma_lds_ranges(const TensorDmaState &state) {
  std::vector<TensorDmaLdsRange> ranges;
  auto append_range = [&](uint32_t address, uint32_t bytes, bool zero_fill) {
    if (!ranges.empty() && ranges.back().address + ranges.back().bytes == address &&
        ranges.back().zero_fill == zero_fill) {
      ranges.back().bytes += bytes;
    } else {
      ranges.push_back({.address = address, .bytes = bytes, .zero_fill = zero_fill});
    }
  };
  if (state.dense_lds_base) {
    const uint32_t size = state.desc.elem_size;
    for_each_dense_lds_range(state, [&](uint32_t address, uint32_t offset, uint32_t bytes) {
      while (bytes) {
        const uint32_t element = offset / size;
        const size_t valid = state.dense_valid_run(element);
        const size_t run = valid ? valid : state.dense_masked_run(element);
        const auto count = static_cast<uint32_t>(std::min<size_t>(bytes, run * size));
        append_range(address, count, !valid);
        bytes -= count;
        address += count;
        offset += count;
      }
    });
    return ranges;
  }
  ranges.reserve(state.elements.size());
  for (const TensorDmaTransferElement &element : state.elements) {
    const uint32_t lds_bytes = state.desc.elem_size - element.lds_dropped_bytes;
    if (lds_bytes == 0 || (state.store_from_lds && !element.in_bounds)) {
      continue;
    }
    append_range(element.lds_address, lds_bytes, !state.store_from_lds && !element.in_bounds);
  }
  return ranges;
}

/// @brief Report a tensor DMA instruction as it issues, before its global
/// requests and LDS writes.
/// @details Called once per instruction, after prepare_tensor has sampled a
/// store's LDS source bytes. A NULL descriptor has no elements and
/// reports no LDS ranges; the emulator still counts it on TENSORcnt, which is an
/// assumption rather than established hardware behavior.
inline void report_issued_tensor_dma(const Instruction &inst, Wavefront &wf,
                                     const TensorDmaState &state) {
  if (!wf.cu().observes_tensor_dma_issue()) {
    return;
  }
  // Use one range when the tile has neither padding nor zero-filled rows.
  if (state.dense_lds_base && !state.desc.pad && !state.desc.gather &&
      state.desc.tile_dims[0] <= state.desc.tensor_dims[0] &&
      state.desc.tile_dims[1] <= state.desc.tensor_dims[1]) {
    const TensorDmaLdsRange range{
        .address = *state.dense_lds_base,
        .bytes = static_cast<uint32_t>(state.payload.size()),
    };
    wf.cu().report_tensor_dma_issue({
        .is_load = !state.store_from_lds,
        .lds_ranges = std::span(&range, 1),
        .instruction = &inst,
    });
    return;
  }
  const std::vector<TensorDmaLdsRange> lds_ranges = tensor_dma_lds_ranges(state);
  wf.cu().report_tensor_dma_issue({
      .is_load = !state.store_from_lds,
      .lds_ranges = lds_ranges,
      .instruction = &inst,
  });
}

inline void report_completed_tensor_dma(const Instruction &inst, Wavefront &wf,
                                        TensorDmaState &state) {
  if (state.outcome != VmAccessOutcome::Complete || state.observation_reported) {
    return;
  }

  state.observation_reported = true;
  if (!wf.cu().observes_tensor_dma_memory_access()) {
    return;
  }

  const size_t observed_address_count =
      state.dense_lds_base ? state.dense_in_bounds_count()
                           : static_cast<size_t>(std::ranges::count_if(
                                 state.elements, &TensorDmaTransferElement::in_bounds));
  if (observed_address_count == 0) {
    return;
  }

  const TensorDmaMemoryAccessObservation access{
      .mnemonic = inst.mnemonic(),
      .pc = state.pc,
      .compute_unit_id = wf.cu().id(),
      .dispatch_id = wf.dispatch_id(),
      .queue_id = wf.queue_id(),
      .workgroup_id = wf.wg_id(),
      .wavefront_id = wf.wf_id(),
      .process_id = wf.process_id(),
      .element_size_bytes = state.desc.elem_size,
      .is_load = !state.store_from_lds,
      .addresses = TensorDmaAddressView::deferred(observed_address_count, &state.desc,
                                                  &materialize_observed_addresses),
      .tile_dim0 = state.desc.tile_dims[0],
      .tile_dim1 = state.desc.tile_rows(),
      .data_size = state.desc.data_size,
      .tensor_dim0_stride =
          static_cast<int64_t>(state.desc.global_strides[0] * state.desc.elem_size),
      .tensor_dim1_stride =
          static_cast<int64_t>(state.desc.global_strides[1] * state.desc.elem_size),
      .operation = inst.amdgpu_operation(),
  };
  wf.cu().report_tensor_dma_memory_access(access);
}

/// Send the arrival a descriptor requests, and report it with the cell already
/// updated.
inline void arrive_atomic_barrier(const TensorDmaDescriptor &desc, Wavefront &wf) {
  const uint32_t addr = wf.lds_base() + desc.atomic_barrier_addr;
  const uint64_t state = wf.lds().read64(addr);
  const uint64_t arrived = lds_barrier_cell_update_arrive(state);
  wf.lds().write64(addr, arrived);
  if (wf.cu().observes_lds_barrier_arrival()) {
    wf.cu().report_lds_barrier_arrival(
        {.source = LdsBarrierArrivalObservation::Source::TensorDma,
         .cell_address = addr,
         .old_state = state,
         .new_state = arrived,
         .phase_completed = lds_barrier_cell_arrive_completes_phase(state)});
  }
}

// Return the number of complete elements copied. A declined span leaves the
// scalar transfer responsible for fault reporting and resumable partial bytes.
inline size_t try_dense_transfer(TensorDmaState &state, Wavefront &wf, size_t remaining) {
  if (state.completed_bytes || state.transfer_token.pending() ||
      (!state.access && wf.process_id() != 0)) {
    return 0;
  }
  const size_t width = state.desc.tile_dims[0];
  const size_t size = state.desc.elem_size;
  const size_t column = state.next_element % width;
  const uint64_t address = state.dense_global_address(state.next_element);
  const size_t row_bytes = width * size;
  auto dest = std::as_writable_bytes(std::span(state.payload)).subspan(state.next_element * size);

  if (state.access && column == 0 && !state.desc.gather) {
    // Every unmasked row has the same valid prefix. Leave its masked
    // columns zero-filled in the original tile order, including on retry.
    const size_t valid_width = std::min(width, remaining);
    const size_t rows =
        std::min((state.dense_row_end() - state.next_element) / width, GpuVmAccess::kMaxReadRows);
    if (rows >= 2 && state.desc.global_strides[0] > valid_width) {
      const VmStridedRead read{address, state.desc.global_strides[0] * size, valid_width * size,
                               row_bytes};
      const size_t advanced = state.access->try_read_strided(read, dest.first(rows * row_bytes));
      if (advanced) {
        return advanced / size;
      }
    }
  }

  constexpr size_t page_size = IdentityAddressSpaceTranslator::kPageSize;
  const size_t limit =
      std::min(GpuVmAccess::kMaxContiguousBytes, page_size - (address % page_size));
  const size_t contiguous = state.desc.gather || state.desc.global_strides[0] == width
                                ? remaining
                                : std::min(remaining, width - column);
  if (state.access && contiguous * size > GpuVmAccess::kMaxContiguousBytes) {
    constexpr size_t batch_bytes = GpuVmAccess::kMaxReadRows * GpuVmAccess::kMaxContiguousBytes;
    const size_t bytes = std::min(contiguous * size, batch_bytes);
    const size_t copied =
        state.access->try_read_strided({address, 0, bytes, bytes}, dest.first(bytes));
    if (copied) {
      return copied / size;
    }
  }
  const size_t count = std::min(contiguous, limit / size);
  if (count < 2) {
    return 0;
  }
  const bool copied =
      state.access
          ? state.access->try_read_contiguous(address, dest.first(count * size))
          : wf.read_gpu_memory(
                address,
                std::span(state.payload).subspan(state.next_element * size, count * size)) ==
                VmAccessOutcome::Complete;
  return copied ? count : 0;
}

// A declined batch has no observable effect. Only the element access below
// publishes faults or advances resumable progress, preserving precise addresses.
inline size_t try_coalesced_transfer(TensorDmaState &state, Wavefront &wf) {
  if (state.dense_lds_base) {
    const size_t valid = state.dense_valid_run(state.next_element);
    return valid ? try_dense_transfer(state, wf, valid) : 0;
  }
  constexpr size_t kCopyBufferBytes = GpuVmAccess::kMaxContiguousBytes;
  constexpr uint64_t kPageBytes = IdentityAddressSpaceTranslator::kPageSize;
  const auto &first = state.elements[state.next_element];
  if (state.transfer_token.pending() || (!state.access && wf.process_id() != 0) ||
      !first.in_bounds || state.completed_bytes != 0) {
    return 0;
  }
  const size_t size = state.desc.elem_size;
  const size_t max_bytes =
      std::min<size_t>(kCopyBufferBytes, kPageBytes - (first.global_address & (kPageBytes - 1)));
  const auto elements = std::span(state.elements).subspan(state.next_element);
  size_t bytes_in_run = size;
  size_t count = 1;
  // Loads stage bytes in tile order. copy_tensor_lds applies LDS padding and
  // clipping when committing the completed transfer.
  for (; count < elements.size() && bytes_in_run + size <= max_bytes;
       ++count, bytes_in_run += size) {
    const auto &next = elements[count];
    if (!next.in_bounds || next.global_address != first.global_address + bytes_in_run ||
        (state.store_from_lds && next.lds_address != first.lds_address + bytes_in_run)) {
      break;
    }
  }
  if (count == 1) {
    return 0;
  }
  auto bytes = std::span(state.payload).subspan(state.next_element * size, bytes_in_run);
  bool copied;
  if (state.access) {
    copied = state.store_from_lds
                 ? state.access->try_write_contiguous(first.global_address, std::as_bytes(bytes))
                 : state.access->try_read_contiguous(first.global_address,
                                                     std::as_writable_bytes(bytes));
  } else {
    copied = (state.store_from_lds
                  ? wf.write_gpu_memory(first.global_address, bytes)
                  : wf.read_gpu_memory(first.global_address, bytes)) == VmAccessOutcome::Complete;
  }
  return copied ? count : 0;
}

template <bool Coalesce = true>
inline VmAccessOutcome resume_tensor_dma_state(TensorDmaState &state, Wavefront &wf,
                                               const Instruction *inst = nullptr) {
  if (state.outcome != VmAccessOutcome::Complete && state.outcome != VmAccessOutcome::Unavailable) {
    return state.outcome;
  }

  if (state.access && !state.transfer_token.pending() && !state.access->info().ready &&
      state.next_element == 0 && state.completed_bytes == 0) {
    state.access = wf.snapshot_vm_access();
    if (!state.access) {
      return state.outcome = VmAccessOutcome::Faulted;
    }
  }

  const size_t elements = state.dense_lds_base ? state.dense_row_end() : state.elements.size();
  while (state.next_element < elements) {
    if constexpr (Coalesce) {
      if (const size_t count = try_coalesced_transfer(state, wf)) {
        state.next_element += count;
        continue;
      }
    }
    if (state.dense_lds_base && !state.dense_valid_run(state.next_element)) {
      state.next_element += state.dense_masked_run(state.next_element);
      continue;
    }
    if (!state.dense_lds_base && !state.elements[state.next_element].in_bounds) {
      ++state.next_element;
      continue;
    }

    const uint64_t address = state.dense_lds_base
                                 ? state.dense_global_address(state.next_element)
                                 : state.elements[state.next_element].global_address;
    const uint32_t size = state.desc.elem_size;
    auto bytes = std::span(state.payload).subspan(state.next_element * size, size);
    VmAccessOutcome outcome;
    if (state.access) {
      outcome = state.store_from_lds
                    ? state.access->write(address, std::as_bytes(bytes), state.completed_bytes,
                                          state.transfer_token)
                    : state.access->read(address, std::as_writable_bytes(bytes),
                                         state.completed_bytes, state.transfer_token);
    } else {
      outcome = state.store_from_lds ? wf.write_gpu_memory(address, bytes)
                                     : wf.read_gpu_memory(address, bytes);
    }
    if (outcome != VmAccessOutcome::Complete) {
      state.outcome = outcome;
      return outcome;
    }
    ++state.next_element;
    state.completed_bytes = 0;
  }

  if (!state.completion_committed) {
    if (state.dense_lds_base) {
      // Commit any masked trailing rows as zeros along with the staged prefix.
      state.next_element = state.dense_element_count();
    }
    if (!state.store_from_lds) {
      copy_tensor_lds(state, wf);
      // The barrier arrival can overwrite bytes inside the tile.
      if (inst) {
        wf.cu().report_lds_destination_written(*inst);
      }
    }
    if (state.desc.atomic_barrier) {
      arrive_atomic_barrier(state.desc, wf);
    }
    state.completion_committed = true;
  }
  state.outcome = VmAccessOutcome::Complete;
  return state.outcome;
}

class ScopedWaitCounter {
public:
  ScopedWaitCounter(Wavefront &wf, WaitCounterType type) : wf_(wf), type_(type) {
    wf_.wait_counters().increment(type_);
  }

  ScopedWaitCounter(const ScopedWaitCounter &) = delete;
  ScopedWaitCounter &operator=(const ScopedWaitCounter &) = delete;
  ScopedWaitCounter(ScopedWaitCounter &&) = delete;
  ScopedWaitCounter &operator=(ScopedWaitCounter &&) = delete;

  ~ScopedWaitCounter() { wf_.release_wait_counter(type_); }

private:
  Wavefront &wf_;
  WaitCounterType type_;
};

template <typename Inst>
util::FailureOr<std::unique_ptr<TensorDmaState>>
acquire_tensor_state(Inst &inst, const Wavefront &wf, bool store_from_lds) {
  auto d0 = read_sgpr_group<4>(wf, inst.vaddr0.encoding_value(), false);
  if (d0.failed()) [[unlikely]] {
    return util::Result::failure();
  }
  auto d1 = read_sgpr_group<8>(wf, inst.vaddr1.encoding_value(), false);
  if (d1.failed()) [[unlikely]] {
    return util::Result::failure();
  }
  auto d2 = read_sgpr_group<4>(wf, inst.vaddr2.encoding_value(), true);
  if (d2.failed()) [[unlikely]] {
    return util::Result::failure();
  }
  // CDNA5 10.11.1 permits VADDR3 == VADDR2 when D3 is unused. Interpret
  // that encoding before its aliased stride bits can become a fifth dimension.
  // Gather groups hold row indices; preserve their existing literal decoding.
  const bool gather = (d0.value()[0] & (1u << 31)) != 0;
  const int d3_encoding = !gather && inst.vaddr3.encoding_value() == inst.vaddr2.encoding_value()
                              ? kSgprNull
                              : inst.vaddr3.encoding_value();
  auto d3 = read_sgpr_group<4>(wf, d3_encoding, true);
  if (d3.failed()) [[unlikely]] {
    return util::Result::failure();
  }
  auto state = inst.template acquire_data<TensorDmaState>(TensorDmaDescriptor{}, store_from_lds);
  parse_descriptor(state->desc, d0.value(), d1.value(), d2.value(), d3.value());
  return state;
}

template <typename Inst>
util::Result execute_tensor_dma(Inst &inst, Wavefront &wf, bool store_from_lds) {
  ScopedWaitCounter counter(wf, WaitCounterType::TENSORCNT);
  if (inst.data() != nullptr && inst.data()->tag() == TENSOR_DMA &&
      inst.template data_as<TensorDmaState>()->outcome != VmAccessOutcome::Unavailable) {
    inst.set_data(nullptr);
  }
  if (inst.data() == nullptr) {
    auto acquired = acquire_tensor_state(inst, wf, store_from_lds);
    if (acquired.failed()) [[unlikely]] {
      return util::Result::failure();
    }
    auto &state = acquired.value();
    state->pc = wf.pc;
    if (state->desc.active() && prepare_tensor(*state, wf).failed()) [[unlikely]] {
      return util::Result::failure();
    }
    // Only a fresh instruction reaches this block: a deferred transfer resumes
    // from its retained state, so each instruction is reported once.
    report_issued_tensor_dma(inst, wf, *state);
    if (wf.instruction_execution_failed()) [[unlikely]] {
      return util::Result::failure();
    }
    inst.set_data(std::move(state));
  }
  TensorDmaState &state = *inst.template data_as<TensorDmaState>();
  if (!state.desc.active()) {
    return util::Result::success();
  }
  state.outcome = resume_tensor_dma_state(state, wf, &inst);
  report_completed_tensor_dma(inst, wf, state);
  return util::Result::success();
}

} // namespace tensor_dma_detail

inline bool is_tensor_dma_instruction(const Instruction &inst) {
  return inst.data() != nullptr && inst.data()->tag() == TENSOR_DMA;
}

inline VmAccessOutcome tensor_dma_outcome(const Instruction &inst) {
  return inst.data_as<tensor_dma_detail::TensorDmaState>()->outcome;
}

inline VmAccessOutcome resume_tensor_dma(Instruction &inst, Wavefront &wf) {
  tensor_dma_detail::TensorDmaState &state = *inst.data_as<tensor_dma_detail::TensorDmaState>();
  state.outcome = tensor_dma_detail::resume_tensor_dma_state(state, wf, &inst);
  tensor_dma_detail::report_completed_tensor_dma(inst, wf, state);
  if (wf.instruction_execution_failed()) [[unlikely]] {
    return VmAccessOutcome::Malformed;
  }
  return state.outcome;
}

template <typename Inst> util::Result execute_tensor_load_to_lds(Inst &inst, Wavefront &wf) {
  return tensor_dma_detail::execute_tensor_dma(inst, wf, false);
}

template <typename Inst> util::Result execute_tensor_store_from_lds(Inst &inst, Wavefront &wf) {
  return tensor_dma_detail::execute_tensor_dma(inst, wf, true);
}

} // namespace amdgpu
} // namespace rocjitsu
