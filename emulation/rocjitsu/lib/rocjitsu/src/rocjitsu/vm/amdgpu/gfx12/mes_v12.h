// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/mes/mes_protocol.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <format>

namespace rocjitsu::amdgpu {

inline constexpr uint32_t kMesV12FrameDwords = 64;
using MesV12Frame = std::array<std::byte, kMesV12FrameDwords * sizeof(uint32_t)>;

enum class MesV12Opcode : uint8_t {
  SetHwResources = 0,
  SetSchedulingConfig = 1,
  AddQueue = 2,
  RemoveQueue = 3,
  PerformYield = 4,
  SetGangPriorityLevel = 5,
  Suspend = 6,
  Resume = 7,
  Reset = 8,
  SetLogBuffer = 9,
  QuerySchedulerStatus = 11,
  SetDebugVmid = 13,
  Misc = 14,
  UpdateRootPageTable = 15,
  AmdLog = 16,
  SetSeMode = 17,
  SetGangSubmit = 18,
  SetHwResources1 = 19,
  InvalidateTlbs = 20,
};

/// @brief Return the aligned API status dword, or zero for an unsupported opcode.
[[nodiscard]] constexpr uint32_t mes_v12_status_dword(MesV12Opcode opcode) {
  switch (opcode) {
  case MesV12Opcode::SetHwResources:
    return 50;
  case MesV12Opcode::SetSchedulingConfig:
    return 34;
  case MesV12Opcode::AddQueue:
    return 38;
  case MesV12Opcode::RemoveQueue:
  case MesV12Opcode::SetLogBuffer:
  case MesV12Opcode::UpdateRootPageTable:
  case MesV12Opcode::AmdLog:
  case MesV12Opcode::SetSeMode:
    return 6;
  case MesV12Opcode::PerformYield:
  case MesV12Opcode::QuerySchedulerStatus:
  case MesV12Opcode::SetDebugVmid:
  case MesV12Opcode::Misc:
  case MesV12Opcode::SetGangSubmit:
  case MesV12Opcode::SetHwResources1:
  case MesV12Opcode::InvalidateTlbs:
    return 2;
  case MesV12Opcode::SetGangPriorityLevel:
  case MesV12Opcode::Suspend:
    return 8;
  case MesV12Opcode::Resume:
    return 4;
  case MesV12Opcode::Reset:
    return 28;
  }
  return 0;
}

/// @brief Decode one scheduler frame from the MES v12 firmware interface.
/// @details Dword offsets include the alignment padding in mes_v12_api_def.h.
/// Report the reason and diagnostic text once for each rejected frame.
[[nodiscard]] inline MesFrameResult decode_mes_v12_frame(const MesV12Frame &frame) {
  const auto dword = [&frame](std::size_t index) {
    const std::byte *bytes = frame.data() + index * sizeof(uint32_t);
    return std::to_integer<uint32_t>(bytes[0]) | (std::to_integer<uint32_t>(bytes[1]) << 8) |
           (std::to_integer<uint32_t>(bytes[2]) << 16) |
           (std::to_integer<uint32_t>(bytes[3]) << 24);
  };
  const auto qword = [&dword](std::size_t index) {
    return dword(index) | (static_cast<uint64_t>(dword(index + 1)) << 32);
  };
  const auto doorbell_offset = [&dword](std::size_t index) {
    return static_cast<uint64_t>(dword(index)) * sizeof(uint32_t);
  };
  const uint32_t header = dword(0);
  constexpr uint32_t kScheduler = 1;
  const uint32_t type = header & 0xf;
  const uint32_t opcode = (header >> 4) & 0xff;
  const uint32_t frame_dwords = (header >> 12) & 0xff;
  const uint32_t status = mes_v12_status_dword(static_cast<MesV12Opcode>(opcode));
  if (type != kScheduler || frame_dwords != kMesV12FrameDwords || status == 0) {
    return MesDecodeError{
        .message = std::format("unsupported MES frame type {}, opcode {}, size {} dwords", type,
                               opcode, frame_dwords)};
  }

  MesCommand command{
      .completion_address = qword(status), .completion_value = qword(status + 2), .operation = {}};
  if (command.completion_address == 0) {
    return MesDecodeError{.message = std::format("cannot publish MES opcode {} completion at {:#x}",
                                                 opcode, command.completion_address)};
  }

  switch (static_cast<MesV12Opcode>(opcode)) {
  case MesV12Opcode::AddQueue: {
    MesQueueKind kind;
    const uint32_t queue_type = dword(28);
    switch (queue_type) {
    case 1:
      kind = MesQueueKind::Compute;
      break;
    case 2:
      kind = MesQueueKind::Sdma;
      break;
    case 3:
      kind = MesQueueKind::Mes;
      break;
    default:
      return MesDecodeError{.message = std::format("unsupported MES queue type {}", queue_type),
                            .unsupported_queue_type = true};
    }
    command.operation = MesAddQueue{.kind = kind,
                                    .process_id = dword(1),
                                    .page_table_base = qword(2),
                                    .process_context_address = qword(10),
                                    .mqd_address = qword(20),
                                    .doorbell_offset = doorbell_offset(18),
                                    .write_pointer_mc = qword(22),
                                    .ring_dwords = dword(30)};
    break;
  }
  case MesV12Opcode::RemoveQueue:
    command.operation = MesRemoveQueue{.doorbell_offset = doorbell_offset(1)};
    break;
  case MesV12Opcode::UpdateRootPageTable:
    command.operation =
        MesUpdateRoot{.page_table_base = qword(2), .process_context_address = qword(4)};
    break;
  case MesV12Opcode::InvalidateTlbs: {
    const uint32_t selector = dword(6);
    const uint8_t selector_kind = static_cast<uint8_t>(selector);
    const uint16_t selector_id = static_cast<uint16_t>(selector >> 16);
    if (selector_kind != 0) {
      return MesDecodeError{
          .message = std::format("unsupported MES TLB invalidation selector {} for id {}",
                                 selector_kind, selector_id)};
    }
    command.operation = MesInvalidateTlbs{.pasid = selector_id};
    break;
  }
  default:
    break; // The remaining supported commands only publish a completion.
  }
  return command;
}

} // namespace rocjitsu::amdgpu
