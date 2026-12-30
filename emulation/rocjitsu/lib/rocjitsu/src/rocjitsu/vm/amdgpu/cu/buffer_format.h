// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_VM_AMDGPU_BUFFER_FORMAT_H_
#define ROCJITSU_VM_AMDGPU_BUFFER_FORMAT_H_

#include "util/result.h"

#include <array>
#include <cstdint>
#include <span>

namespace rocjitsu::amdgpu {
class Wavefront;
class ComputeUnitCore;
class VectorMemState;

enum class BufferFormatEncoding : uint8_t { Gfx9, Rdna1, Rdna2, Gfx11, Gfx1250 };

/// GFX10 and gfx1100 zero-fill missing channels. Native gfx1201 replicates X.
/// Zero-fill remains an extrapolation for CDNA1-4 and RDNA3.5.
enum class BufferStoreMissingChannel { Zero, ReplicateFirst };

enum class BufferNumberFormat { Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float };

/// Decoded once at instruction setup and retained through memory completion.
class BufferFormat {
public:
  std::array<uint32_t, 4> widths{};
  BufferNumberFormat number = BufferNumberFormat::Uint;

  // Image formats with a shared exponent or padding use more storage
  // than the sum of their logical channel widths.
  enum class Packing : uint8_t { Contiguous, Rgb9E5, Stencil32, Depth32 };
  Packing packing = Packing::Contiguous;

  uint32_t byte_size() const {
    if (packing == Packing::Rgb9E5) {
      return 4;
    }
    if (packing == Packing::Stencil32 || packing == Packing::Depth32) {
      return 8;
    }
    uint32_t bits = 0;
    for (uint32_t width : widths) {
      bits += width;
    }
    return bits / 8;
  }
  /// Untyped RDNA loads repeat stored channels. Literal selectors stay unchanged.
  uint32_t wrap_load_selectors(uint32_t selectors) const;
  uint32_t component_count() const {
    uint32_t count = 0;
    for (uint32_t width : widths) {
      count += width != 0;
    }
    return count;
  }
};

/// @brief Whether an image store's descriptor selectors have measured inverse routing.
bool image_store_selectors_supported(const BufferFormat &format, uint32_t selectors, bool rdna);

/// @brief Decode @p state format/encoding, retaining channel widths and texel size.
/// @returns False for an invalid resource format and failure for reserved encodings.
util::FailureOr<bool> prepare_buffer_format_state(VectorMemState &state);
util::FailureOr<bool> prepare_image_format(VectorMemState &state);
/// Decode texture-only storage formats in addition to the ordinary formatted buffer IDs.
util::FailureOr<BufferFormat> decode_image_texel_format(uint32_t format,
                                                        BufferFormatEncoding encoding);

/// Storage formats that carry a depth value through the RDNA sampler.
constexpr bool rdna_image_depth_format(uint32_t format, BufferFormatEncoding encoding) {
  return format == 7 || format == 22 ||
         (encoding == BufferFormatEncoding::Gfx11
              ? format == 75 || format == 76 || format == 78 || format == 81
              : format == 141 || format == 143);
}
util::FailureOr<BufferFormat>
decode_buffer_format(uint32_t format, BufferFormatEncoding encoding = BufferFormatEncoding::Gfx11);

/// GFX9 combines DFMT | (NFMT << 4); RDNA uses its generation's FORMAT table.
/// The memory footprint is independent of the instruction's VGPR count.
util::FailureOr<uint32_t>
buffer_format_bytes(uint32_t format, BufferFormatEncoding encoding = BufferFormatEncoding::Gfx11);
util::FailureOr<std::array<uint32_t, 4>>
unpack_buffer_format(uint32_t format, uint32_t selectors, std::span<const uint8_t> bytes,
                     BufferFormatEncoding encoding = BufferFormatEncoding::Gfx11);
/// @brief Pack an untyped descriptor-selected store, including DST_SEL qualification.
/// For a single-channel FLOAT32 buffer with zero selectors, W supplies R when
/// present. Otherwise the store uses @p missing.
util::Result
pack_buffer_format(uint32_t format, uint32_t selectors, std::span<const uint32_t> components,
                   std::span<uint8_t> bytes,
                   BufferFormatEncoding encoding = BufferFormatEncoding::Gfx11,
                   BufferStoreMissingChannel missing = BufferStoreMissingChannel::Zero);

/// Snapshot the descriptor before issuing the memory request. A negative format
/// selects the resource's FORMAT/DST_SEL fields; MTBUF supplies its own format.
util::FailureOr<bool> prepare_buffer_format(Wavefront &wf, VectorMemState &state, uint32_t resource,
                                            int format, uint32_t components);
void capture_buffer_format_store(Wavefront &wf, VectorMemState &state, uint32_t data_base,
                                 bool raw = false);
void complete_buffer_format_load(Wavefront &wf, ComputeUnitCore &cu, const VectorMemState &state);
} // namespace rocjitsu::amdgpu

#endif // ROCJITSU_VM_AMDGPU_BUFFER_FORMAT_H_
