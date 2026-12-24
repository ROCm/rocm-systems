// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_ISA_ARCH_AMDGPU_CDNA5_ADDR_CALC_H_
#define ROCJITSU_ISA_ARCH_AMDGPU_CDNA5_ADDR_CALC_H_

/// @file Address calculation helpers for gfx1250 memory instructions.

#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/shared/mtype.h"
#include "rocjitsu/vm/amdgpu/cu/lds.h"

#include <cstdint>
#include <optional>

namespace rocjitsu::amdgpu {
class Wavefront;
class VectorMemState;
class ScalarMemState;
} // namespace rocjitsu::amdgpu

namespace rocjitsu::cdna5 {

/// @brief Decoded CDNA5 buffer resource descriptor fields.
struct BufferResource {
  uint64_t base_address = 0;         ///< 57-bit byte address from SRD bits 56:0.
  uint64_t num_records = 0;          ///< 45-bit buffer size in bytes.
  uint32_t raw_stride = 0;           ///< Unscaled 14-bit byte stride.
  uint32_t stride = 0;               ///< Effective byte stride after scaling.
  uint8_t stride_scale_encoding = 0; ///< Encoding selecting multiplier 1, 4, 8, or 32.
  bool swizzle_enabled = false;      ///< SRD bit 124.
  bool oob_select = false;           ///< SRD bit 125.
  uint8_t type = 0;                  ///< SRD bits 127:126; zero identifies a buffer.
};

BufferResource decode_buffer_resource(uint32_t srd0, uint32_t srd1, uint32_t srd2, uint32_t srd3);

/// @brief Sign-extend a CDNA5 24-bit IOFFSET field.
inline int32_t signed_ioffset(uint32_t ioffset) { return static_cast<int32_t>(ioffset << 8) >> 8; }

std::optional<uint64_t> smem_calculate_address(const SmemMachineInst &inst, amdgpu::Wavefront &wf,
                                               uint32_t access_size_bytes,
                                               amdgpu::ScalarMemState *state = nullptr);

void flat_calculate_addresses(const VflatMachineInst &inst, amdgpu::Wavefront &wf,
                              amdgpu::VectorMemState &d);

void flat_calculate_addresses(const VglobalMachineInst &inst, amdgpu::Wavefront &wf,
                              amdgpu::VectorMemState &d);

/// @brief Whether an address is in one of the two global memory segments, whose
/// top byte is all zeros or all ones (CDNA5 ISA 6.10).
constexpr bool in_global_segment(uint64_t address) {
  const uint64_t top_byte = address >> 56;
  return top_byte == 0x00 || top_byte == 0xff;
}

/// @brief Compute an absolute async LDS address within the workgroup allocation.
///
/// @returns amdgpu::kInvalidLdsAddress when any byte in the access is outside
/// the allocation or the absolute address equals the reserved invalid value or
/// cannot be represented in 32 bits.
uint32_t async_lds_lane_address(const VglobalMachineInst &inst, const amdgpu::Wavefront &wf,
                                uint32_t lds_operand, uint32_t access_size_bytes);

/// @brief The LDS bytes one lane of an async store reads.
struct AsyncLdsSource {
  uint32_t address = amdgpu::kInvalidLdsAddress; ///< Absolute LDS address, or invalid.
  uint32_t bytes = 0; ///< Leading bytes read from address; the rest read zero.
};

/// @brief Compute the LDS source of one async store lane.
///
/// @returns the absolute address and the leading bytes of the access inside
/// the wave's allocation; bytes past it read zero. That out-of-range behavior
/// is a modeling choice: the ISA specifies it for async loads only. A lane that
/// reads no bytes returns amdgpu::kInvalidLdsAddress.
AsyncLdsSource async_lds_lane_source(const VglobalMachineInst &inst, const amdgpu::Wavefront &wf,
                                     uint32_t lds_operand, uint32_t access_size_bytes);

void flat_calculate_addresses(const VscratchMachineInst &inst, amdgpu::Wavefront &wf,
                              amdgpu::VectorMemState &d);

void mubuf_calculate_addresses(const VbufferMachineInst &inst, amdgpu::Wavefront &wf,
                               amdgpu::VectorMemState &d);

void ds_calculate_addresses(const VdsMachineInst &inst, amdgpu::Wavefront &wf,
                            amdgpu::VectorMemState &d);

/// @brief Compute CDNA5 DS transpose addresses with EXEC treated as all ones.
void ds_calculate_addresses_all_lanes(const VdsMachineInst &inst, amdgpu::Wavefront &wf,
                                      amdgpu::VectorMemState &d);

inline amdgpu::Mtype mtype_from_bits(bool sc0, bool sc1) {
  if (sc1) {
    return amdgpu::Mtype::UC;
  }
  if (sc0) {
    return amdgpu::Mtype::CC;
  }
  return amdgpu::Mtype::RW;
}

} // namespace rocjitsu::cdna5

#endif // ROCJITSU_ISA_ARCH_AMDGPU_CDNA5_ADDR_CALC_H_
