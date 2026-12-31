// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/circular_ring_reader.h"
#include "rocjitsu/vm/amdgpu/mes/mes_command.h"
#include "rocjitsu/vm/amdgpu/queue_registers.h"

#include <array>
#include <cstdint>
#include <string>
#include <variant>

namespace rocjitsu::amdgpu {

/// @brief Scheduler-visible state decoded from a queue descriptor.
struct ComputeMqd {
  ComputeHqd hqd;
  bool aql;
  uint32_t error; ///< CP_HQD_ERROR.
};
struct SdmaMqd {
  SdmaRing ring;
  uint64_t write_pointer_address;
  uint32_t engine_id;
  uint32_t context_switch_status;
};

struct MesDecodeError {
  std::string message;
  bool unsupported_queue_type = false;
};
using MesFrameResult = std::variant<MesCommand, MesDecodeError, VmAccessOutcome>;

/// @brief Bind the wire decoder and descriptor layout when the SoC selects its MES interface.
struct MesProtocol {
  uint32_t frame_dwords;
  MesFrameResult (*read_frame)(const GpuVmAccess &, uint64_t base, uint64_t ring_bytes,
                               uint64_t offset);
  VmAccessOutcome (*read_compute)(const GpuVmAccess &, uint64_t address, ComputeMqd &);
  VmAccessOutcome (*read_sdma)(const GpuVmAccess &, uint64_t address, SdmaMqd &);
  uint32_t sdma_cursor_offset; ///< Bytes from the start of the descriptor.
  uint32_t sdma_status_offset;
  uint32_t sdma_terminal_mask;
  uint32_t compute_error_offset; ///< Bytes from the start of the descriptor.
  uint32_t compute_aql_error_mask;
};

/// @brief Read a frame of the selected wire size, including a wrap at the ring boundary.
template <uint32_t Dwords, auto Decode>
MesFrameResult read_mes_frame(const GpuVmAccess &access, uint64_t base, uint64_t ring_bytes,
                              uint64_t offset) {
  std::array<std::byte, Dwords * sizeof(uint32_t)> bytes{};
  const auto result = CircularRingReader(base, ring_bytes).read(access, offset, bytes);
  if (result != VmAccessOutcome::Complete) {
    return result;
  }
  return Decode(bytes);
}

} // namespace rocjitsu::amdgpu
